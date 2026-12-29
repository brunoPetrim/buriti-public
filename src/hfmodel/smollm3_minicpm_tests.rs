//! Round a71: SmolLM3 folders (float and MLX) and the MiniCPM5 pre-tokenizer in the folder loader. The folders are written by the tests (tiny
//! random weights, Hugging Face naming); the expected GGUF is written here from the llama.cpp conventions (`SmolLM3Model(LlamaModel)` of
//! `conversion/llama.py` at b13683: the Llama tensor names, the Q/K row permutation, `rope.dimension_count`) with the repo's own GGUF
//! writer, and the engine must give BIT-IDENTICAL logits and KV bytes for both, batch and token by token. Nothing here reads a real model.
//!
//! Planted bugs: `BURITI_PLANT_A71_HFARCH=1..8` (see `plant71` in arch.rs).

use std::path::Path;

use serde_json::{json, Value as J};

use super::{build_virtual_gguf, check_config, BuildOpts};
use crate::engine::ChatMsg;
use crate::errcode::code_of;
use crate::hfmodel::safetensors::{write_safetensors, StDtype};
use crate::hfmodel::testkit::{bf16_bytes, f16_bytes, f32_bytes, rand_f32, tmp_dir, write_text, TmpDir};
use crate::hfmodel::testkit_mlx::quantize_ref;
use crate::hfmodel::testkit_model::run::{batch, each, model_of, prompt, same, same_gguf};
use crate::hfmodel::testkit_model::{q4_1_twin, round_to, write_gguf_file};
use crate::hfmodel::testkit_tok::{byte_char, toy_tokenizer_json_with, ToyOpts};
use crate::hfmodel::tokenizer::{tokenizer_meta, REGEX_MINICPM5_DIGITS, REGEX_MINICPM5_REST};
use crate::native::gguf::{Gguf, Value};
use crate::native::model::Model;
use crate::native::Tokenizer;

const SMOLLM3_TEMPLATE: &str = include_str!("../../tools/fixtures/templates/smollm3.jinja");
const MINICPM5_TEMPLATE: &str = include_str!("../../tools/fixtures/templates/minicpm5.jinja");

/// 5 layers, so the first one without RoPE (the 4th) is in the model.
const L: usize = 5;
const E: usize = 64;
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 16;
const FF: usize = 96;
const V: usize = 300;

type Hf = Vec<(String, Vec<usize>, Vec<f32>)>;
type Tw = (String, Vec<usize>, u32, Vec<u8>);

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(uncoded) {e}"))
}

/// SmolLM3 in Hugging Face naming, tied head (no `lm_head`), no biases.
fn weights(seed: u64, dt: StDtype) -> Hf {
    let mut out: Hf = Vec::new();
    let mut k = 0u64;
    let mut add = |name: String, shape: Vec<usize>, amp: f32, off: f32| {
        k += 1;
        let v = rand_f32(seed * 7919 + k * 104729, shape.iter().product(), amp).into_iter().map(|x| round_to(dt, x + off)).collect();
        out.push((name, shape, v));
    };
    let amp = |cols: usize| 2.5 / (cols as f32).sqrt();
    add("model.embed_tokens.weight".into(), vec![V, E], amp(E), 0.0);
    for i in 0..L {
        let l = |s: &str| format!("model.layers.{i}.{s}.weight");
        add(l("input_layernorm"), vec![E], 0.3, 1.0);
        add(l("post_attention_layernorm"), vec![E], 0.3, 1.0);
        add(l("self_attn.q_proj"), vec![NH * HD, E], amp(E), 0.0);
        add(l("self_attn.k_proj"), vec![NKV * HD, E], amp(E), 0.0);
        add(l("self_attn.v_proj"), vec![NKV * HD, E], amp(E), 0.0);
        add(l("self_attn.o_proj"), vec![E, NH * HD], amp(NH * HD), 0.0);
        add(l("mlp.gate_proj"), vec![FF, E], amp(E), 0.0);
        add(l("mlp.up_proj"), vec![FF, E], amp(E), 0.0);
        add(l("mlp.down_proj"), vec![E, FF], amp(FF), 0.0);
    }
    add("model.norm.weight".into(), vec![E], 0.3, 1.0);
    out
}

/// The keys of the real SmolLM3 3B `config.json` that matter, with the toy sizes (it states no `tie_word_embeddings` and no `head_dim`).
fn cfg(edit: &dyn Fn(&mut J)) -> J {
    let nope: Vec<u32> = (0..L).map(|i| u32::from(i != 3)).collect();
    let mut c = json!({"model_type": "smollm3", "architectures": ["SmolLM3ForCausalLM"], "hidden_size": E, "intermediate_size": FF, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "vocab_size": V, "rms_norm_eps": 1e-6, "rope_theta": 5000000.0, "rope_scaling": null,
        "max_position_embeddings": 512, "hidden_act": "silu", "attention_bias": false, "mlp_bias": false, "use_sliding_window": false, "sliding_window": null,
        "no_rope_layer_interval": 4, "no_rope_layers": nope, "layer_types": vec!["full_attention"; L]});
    edit(&mut c);
    c
}

fn write_float(c: &J, hf: &Hf) -> TmpDir {
    let d = tmp_dir("a71-float");
    write_text(&d.path, "config.json", &c.to_string());
    let raws: Vec<Vec<u8>> = hf.iter().map(|(_, _, v)| bf16_bytes(v)).collect();
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = hf.iter().zip(&raws).map(|((n, s, _), b)| (n.as_str(), StDtype::BF16, s.as_slice(), b.as_slice())).collect();
    write_safetensors(&d.path.join("model.safetensors"), &list, Some("pt"));
    d
}

/// MLX 4-bit (group 32): every 2-D tensor quantized, the norms in f16.
fn write_mlx(c: &J, hf: &Hf) -> TmpDir {
    let d = tmp_dir("a71-mlx");
    let mut c = c.clone();
    c["quantization"] = json!({"group_size": 32, "bits": 4});
    write_text(&d.path, "config.json", &c.to_string());
    let mut raws: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (n, s, v) in hf {
        if s.len() == 1 {
            raws.push((n.clone(), StDtype::F16, s.clone(), f16_bytes(v)));
            continue;
        }
        let q = quantize_ref(v, s[0], s[1], 4, 32, StDtype::F16).unwrap();
        let p = n.trim_end_matches(".weight");
        raws.push((n.clone(), StDtype::U32, vec![s[0], s[1] / 8], q.packed));
        raws.push((format!("{p}.scales"), StDtype::F16, vec![s[0], s[1] / 32], q.scales));
        raws.push((format!("{p}.biases"), StDtype::F16, vec![s[0], s[1] / 32], q.biases));
    }
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = raws.iter().map(|(n, t, s, b)| (n.as_str(), *t, s.as_slice(), b.as_slice())).collect();
    write_safetensors(&d.path.join("model.safetensors"), &list, Some("mlx"));
    d
}

/// The converter's `permute`: `reshape(heads, 2, half, cols).swapaxes(1, 2)`, as `perm[new row] = old row`.
fn perm(rows: usize, heads: usize) -> Vec<usize> {
    let half = rows / heads / 2;
    let mut p = Vec::with_capacity(rows);
    for h in 0..heads {
        for b in 0..half {
            for a in 0..2 {
                p.push(h * 2 * half + a * half + b);
            }
        }
    }
    p
}

/// The tensors of the converted GGUF. `mlx` keeps the 4-bit codes (Q4_1), else BF16; `permute` false is the wrong file of the negative test.
fn twin(hf: &Hf, mlx: bool, permute: bool) -> Vec<Tw> {
    hf.iter()
        .map(|(name, shape, vals)| {
            let (blk, rest) = match name.strip_prefix("model.layers.").and_then(|r| r.split_once('.')) {
                Some((i, rest)) => (format!("blk.{i}."), rest),
                None => (String::new(), name.as_str()),
            };
            let g = match rest {
                "model.embed_tokens.weight" => "token_embd.weight",
                "model.norm.weight" => "output_norm.weight",
                "input_layernorm.weight" => "attn_norm.weight",
                "post_attention_layernorm.weight" => "ffn_norm.weight",
                "self_attn.q_proj.weight" => "attn_q.weight",
                "self_attn.k_proj.weight" => "attn_k.weight",
                "self_attn.v_proj.weight" => "attn_v.weight",
                "self_attn.o_proj.weight" => "attn_output.weight",
                "mlp.gate_proj.weight" => "ffn_gate.weight",
                "mlp.up_proj.weight" => "ffn_up.weight",
                "mlp.down_proj.weight" => "ffn_down.weight",
                other => panic!("unmapped tensor {other}"),
            };
            let g = format!("{blk}{g}");
            if shape.len() == 1 {
                return (g, vec![shape[0]], 0, f32_bytes(vals));
            }
            let (rows, cols) = (shape[0], shape[1]);
            let p = match rest {
                "self_attn.q_proj.weight" if permute => Some(perm(rows, NH)),
                "self_attn.k_proj.weight" if permute => Some(perm(rows, NKV)),
                _ => None,
            };
            if mlx {
                let q = quantize_ref(vals, rows, cols, 4, 32, StDtype::F16).unwrap();
                return (g, vec![cols, rows], 3, q4_1_twin(&q, rows, cols, 32, StDtype::F16, p.as_deref()));
            }
            let moved: Vec<f32> = match &p {
                Some(p) => p.iter().flat_map(|r| vals[r * cols..(r + 1) * cols].iter().copied()).collect(),
                None => vals.clone(),
            };
            (g, vec![cols, rows], 30, bf16_bytes(&moved))
        })
        .collect()
}

fn meta() -> Vec<(String, Value)> {
    let k = |s: &str| format!("smollm3.{s}");
    let u = |v: usize| Value::U(v as u64);
    vec![
        ("general.architecture".to_string(), Value::S("smollm3".into())),
        (k("block_count"), u(L)),
        (k("context_length"), u(512)),
        (k("embedding_length"), u(E)),
        (k("feed_forward_length"), u(FF)),
        (k("attention.head_count"), u(NH)),
        (k("attention.head_count_kv"), u(NKV)),
        (k("attention.layer_norm_rms_epsilon"), Value::F(1e-6f32 as f64)),
        (k("rope.freq_base"), Value::F(5000000.0)),
        (k("rope.dimension_count"), u(HD)),
    ]
}

/// The tokenizer keys both sides get in the weight tests: the 256 bytes, the control tokens and plain extras.
fn tok() -> Vec<(String, Value)> {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i64; 256];
    for t in ["<|end_of_text|>", "<|im_start|>", "<|im_end|>"] {
        tokens.push(t.into());
        types.push(3);
    }
    while tokens.len() < V {
        tokens.push(format!("extra{}", tokens.len()));
        types.push(1);
    }
    vec![
        ("tokenizer.ggml.model".into(), Value::S("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::S("smaug-bpe".into())),
        ("tokenizer.ggml.tokens".into(), Value::A(tokens.into_iter().map(Value::S).collect())),
        ("tokenizer.ggml.token_type".into(), Value::A(types.into_iter().map(Value::I).collect())),
        ("tokenizer.ggml.merges".into(), Value::A(vec![Value::S("z z".into())])),
        ("tokenizer.ggml.eos_token_id".into(), Value::U(258)),
        ("tokenizer.ggml.add_bos_token".into(), Value::B(false)),
        ("tokenizer.chat_template".into(), Value::S("<|im_start|>system\n## Metadata Reasoning Mode".into())),
    ]
}

fn compare(mlx: bool, permute: bool) -> Result<(), String> {
    let hf = weights(5, if mlx { StDtype::F16 } else { StDtype::BF16 });
    let c = cfg(&|_| {});
    let dir = if mlx { write_mlx(&c, &hf) } else { write_float(&c, &hf) };
    let virt = build_virtual_gguf(&dir.path, &BuildOpts { tokenizer_meta: Some(tok()), ..Default::default() })?;
    let out = tmp_dir("a71-twin");
    let path = out.path.join("twin.gguf");
    let mut m = meta();
    m.extend(tok());
    write_gguf_file(&path, &m, &twin(&hf, mlx, permute));
    same_gguf(&virt, &Gguf::open(&path)?)?;
    let (mv, mr) = (model_of(virt, false)?, Model::load_with(&path, false)?);
    let toks = prompt();
    same(&batch(&mv, &toks), &batch(&mr, &toks), "batch")?;
    same(&each(&mv, &toks), &each(&mr, &toks), "token by token")
}

#[test]
fn a71_smollm3_folders_equal_their_gguf_twin_bit_for_bit() {
    compare(false, true).unwrap_or_else(|e| panic!("float: {e}"));
    compare(true, true).unwrap_or_else(|e| panic!("mlx 4-bit: {e}"));
    // the comparison sees a missing permutation
    assert!(compare(false, false).unwrap_err().contains("attn_"), "a file whose Q and K rows were not moved is another file");
}

#[test]
fn a71_smollm3_config_says_what_the_engine_does() {
    let facts = |edit: &dyn Fn(&mut J)| check_config(&cfg(edit)).map(|f| f.arch.to_string());
    assert_eq!(facts(&|_| {}).unwrap(), "smollm3");
    // the interval alone, or neither key (4 is the default of the format)
    assert_eq!(facts(&|c| { c.as_object_mut().unwrap().remove("no_rope_layers"); }).unwrap(), "smollm3");
    assert_eq!(facts(&|c| { let o = c.as_object_mut().unwrap(); o.remove("no_rope_layers"); o.remove("no_rope_layer_interval"); o.remove("layer_types"); }).unwrap(), "smollm3");
    let bad: [(&str, &dyn Fn(&mut J)); 9] = [
        ("RoPE on in the 4th layer", &|c: &mut J| c["no_rope_layers"] = json!([1, 1, 1, 1, 1])),
        ("RoPE off in the 2nd layer", &|c: &mut J| c["no_rope_layers"] = json!([1, 0, 1, 0, 1])),
        ("a layer missing", &|c: &mut J| c["no_rope_layers"] = json!([1, 1, 1, 0])),
        ("another interval", &|c: &mut J| { c.as_object_mut().unwrap().remove("no_rope_layers"); c["no_rope_layer_interval"] = json!(2); }),
        ("a sliding layer", &|c: &mut J| c["layer_types"][1] = json!("sliding_attention")),
        ("sliding window", &|c: &mut J| c["use_sliding_window"] = json!(true)),
        ("attention bias", &|c: &mut J| c["attention_bias"] = json!(true)),
        ("feed-forward bias", &|c: &mut J| c["mlp_bias"] = json!(true)),
        ("another activation", &|c: &mut J| c["hidden_act"] = json!("gelu")),
    ];
    for (what, edit) in &bad {
        assert_eq!(code(&facts(*edit).expect_err(what)), "err_hf_config", "{what}");
    }
    assert_eq!(code(&facts(&|c| c["rope_scaling"] = json!({"rope_type": "linear", "factor": 2.0})).unwrap_err()), "err_hf_rope");
    assert_eq!(code(&facts(&|c| c["rope_scaling"] = json!({"rope_type": "yarn", "factor": 2.0})).unwrap_err()), "err_hf_rope");
}

// ---------------------------------------------------------------------------------------------------------------------
// tokenizers
// ---------------------------------------------------------------------------------------------------------------------

const S3_ADDED: &[(&str, bool)] = &[("<|begin_of_text|>", true), ("<|end_of_text|>", true), ("<|im_start|>", true), ("<|im_end|>", true)];
const MC_ADDED: &[(&str, bool)] = &[("<s>", true), ("</s>", true), ("<|im_start|>", true), ("<|im_end|>", true)];

/// A whole SmolLM3 folder: weights, config and a toy byte-level tokenizer of exactly `V` tokens (the template is a file, as in the real folder).
fn smollm3_folder(tokenizer: &str) -> TmpDir {
    let d = write_float(&cfg(&|c| { c["bos_token_id"] = json!(V - 4); c["eos_token_id"] = json!(V - 1); }), &weights(9, StDtype::BF16));
    write_text(&d.path, "tokenizer.json", tokenizer);
    write_text(&d.path, "tokenizer_config.json", &json!({"bos_token": null, "eos_token": "<|im_end|>"}).to_string());
    write_text(&d.path, "chat_template.jinja", SMOLLM3_TEMPLATE);
    d
}

fn str_of(m: &[(String, Value)], key: &str) -> String {
    m.iter().find(|(k, _)| k == key).and_then(|(_, v)| v.as_str()).unwrap_or("").to_string()
}

#[test]
fn a71_smollm3_folder_uses_the_engines_own_tokenizer_and_chat_format() {
    let toy = |llama_regex: bool| toy_tokenizer_json_with(V - 256 - S3_ADDED.len(), S3_ADDED, ToyOpts { llama_regex, nfc: false, ..ToyOpts::default() });
    let d = smollm3_folder(&toy(true));
    let m = tokenizer_meta(&d.path, "smollm3", V).unwrap();
    assert_eq!((str_of(&m, "tokenizer.ggml.model"), str_of(&m, "tokenizer.ggml.pre")), ("gpt2".to_string(), "smaug-bpe".to_string()));
    let g = build_virtual_gguf(&d.path, &BuildOpts::default()).unwrap();
    let t = Tokenizer::from_gguf(&g).unwrap();
    let ids = t.chat_prompt(&[ChatMsg { role: "user".into(), content: "hi".into() }]);
    let (start, end) = (V as u32 - 2, V as u32 - 1);
    assert_eq!(ids[0], start, "no BOS: the prompt starts with <|im_start|>");
    assert_eq!(ids.iter().filter(|i| **i == start).count(), 3, "the system block the template writes, the user and the answer");
    assert!(ids.contains(&end));
    // the same expression under another architecture keeps its old name, and another expression is not a SmolLM3 tokenizer
    assert_eq!(str_of(&tokenizer_meta(&d.path, "llama", V).unwrap(), "tokenizer.ggml.pre"), "llama-bpe");
    let q = smollm3_folder(&toy(false));
    assert_eq!(code(&tokenizer_meta(&q.path, "smollm3", V).unwrap_err()), "err_hf_pretok");
}

/// The toy tokenizer with the three pre-tokenizer steps of the real MiniCPM5 file.
fn minicpm_tokenizer(edit: &dyn Fn(&mut J)) -> String {
    let mut t: J = serde_json::from_str(&toy_tokenizer_json_with(20, MC_ADDED, ToyOpts { nfc: false, ..ToyOpts::default() })).unwrap();
    let split = |r: &str| json!({"type": "Split", "pattern": {"Regex": r}, "behavior": "Isolated", "invert": false});
    t["pre_tokenizer"] = json!({"type": "Sequence", "pretokenizers": [split(REGEX_MINICPM5_DIGITS), split(REGEX_MINICPM5_REST),
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]});
    t["post_processor"] = json!({"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}], "pair": [], "special_tokens": {}});
    edit(&mut t);
    t.to_string()
}

fn minicpm_dir(edit: &dyn Fn(&mut J)) -> TmpDir {
    let d = tmp_dir("a71-mc");
    write_text(&d.path, "tokenizer.json", &minicpm_tokenizer(edit));
    write_text(&d.path, "tokenizer_config.json", &json!({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}).to_string());
    write_text(&d.path, "chat_template.jinja", MINICPM5_TEMPLATE);
    d
}

const MCV: usize = 256 + 20 + 4;

fn engine_tokenizer(meta: Vec<(String, Value)>) -> Tokenizer {
    let mut m: std::collections::HashMap<String, Value> = meta.into_iter().collect();
    m.insert("general.architecture".into(), Value::S("llama".into()));
    Tokenizer::from_gguf(&Gguf::from_parts(m, std::collections::HashMap::new(), Vec::new())).unwrap()
}

#[test]
fn a71_minicpm5_folder_uses_the_two_step_pre_tokenizer() {
    let d = minicpm_dir(&|_| {});
    let m = tokenizer_meta(&d.path, "llama", MCV).unwrap();
    assert_eq!((str_of(&m, "tokenizer.ggml.model"), str_of(&m, "tokenizer.ggml.pre")), ("gpt2".to_string(), "minicpm5".to_string()));
    assert!(m.iter().any(|(k, v)| k == "tokenizer.ggml.add_bos_token" && matches!(v, Value::B(true))), "the post-processor writes <s>");
    let t = engine_tokenizer(m);
    let ids = t.chat_prompt(&[ChatMsg { role: "user".into(), content: "hi".into() }]);
    let id = |k: usize| (256 + 20 + k) as u32;
    assert_eq!(&ids[..2], &[id(0), id(2)], "<s> once, then <|im_start|>: the engine's own MiniCPM5 chat format");
    assert_eq!(ids.iter().filter(|i| **i == id(0)).count(), 1);
}

#[test]
fn a71_minicpm5_pre_tokenizer_is_compared_exactly() {
    let refused = |arch: &str, edit: &dyn Fn(&mut J)| {
        let d = minicpm_dir(edit);
        match tokenizer_meta(&d.path, arch, MCV) {
            Ok(m) => panic!("accepted as {}", str_of(&m, "tokenizer.ggml.pre")),
            Err(e) => assert_eq!(code(&e), "err_hf_pretok", "{e}"),
        }
    };
    refused("llama", &|t| t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(r"\p{N}{1,2}"));
    refused("llama", &|t| t["pre_tokenizer"]["pretokenizers"][1]["pattern"]["Regex"] = json!(r"\p{L}+"));
    refused("llama", &|t| t["pre_tokenizer"]["pretokenizers"][1]["behavior"] = json!("Removed"));
    refused("llama", &|t| t["pre_tokenizer"]["pretokenizers"][2]["use_regex"] = json!(true));
    refused("llama", &|t| t["pre_tokenizer"]["pretokenizers"].as_array_mut().unwrap().swap(0, 1));
    // only the Llama architecture has this chat format in the engine
    refused("qwen2", &|_| {});
    refused("smollm3", &|_| {});
}

/// The real SmolLM3 or MiniCPM5 folder needs no `#[ignore]` test of its own: `real_tests::mlx_real_model_direct_against_gguf` compares the token
/// ids of the folder with those of the GGUF file (they must be equal) and the logits. This checks only the size of the tokenizer the engine builds.
#[test]
fn a71_the_toy_tokenizers_have_the_size_they_say() {
    let d = minicpm_dir(&|_| {});
    let j: J = serde_json::from_str(&std::fs::read_to_string(Path::new(&d.path).join("tokenizer.json")).unwrap()).unwrap();
    assert_eq!(j["model"]["vocab"].as_object().unwrap().len() + j["added_tokens"].as_array().unwrap().len(), MCV);
}
