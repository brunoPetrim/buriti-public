//! Tests of the folder -> GGUF file converter (D151). The converted file is compared with the INDEPENDENT twin writer of
//! `testkit_model` (GGUF names, own permutation, own metadata list), then loaded by the engine: logits and KV bytes must be
//! bit-identical to the twin's, batch and token by token.

use std::path::PathBuf;

use super::*;
use crate::errcode::code_of;
use crate::hfmodel::arch::FAULT;
use crate::hfmodel::testkit::{tmp_dir, TmpDir};
use crate::hfmodel::testkit_model::run::{batch, each, prompt, same, same_gguf};
use crate::hfmodel::testkit_model::*;
use crate::native::model::Model;

fn with_fault<R>(n: u8, f: impl FnOnce() -> R) -> R {
    FAULT.with(|c| c.set(n));
    let r = f();
    FAULT.with(|c| c.set(0));
    r
}

fn out_dir(tag: &str) -> (TmpDir, PathBuf) {
    let d = tmp_dir(tag);
    let p = d.path.join("out.gguf");
    (d, p)
}

fn opts(spec: &TinySpec, target: Target, slab: usize) -> ConvertOpts {
    ConvertOpts { target, tokenizer_meta: Some(toy_tokenizer_meta(spec)), slab_bytes: slab, name: Some("tiny".into()), ..Default::default() }
}

/// Opens the converted file with the two bookkeeping keys the twin does not have removed.
fn open_plain(p: &std::path::Path) -> Gguf {
    let mut g = Gguf::open(p).unwrap();
    g.meta.remove("general.name");
    g.meta.remove("general.file_type");
    g
}

fn check(spec: &TinySpec, x: &Extra, target: Target, twin_ty: u32, slab: usize) -> Result<(), String> {
    let dir = float_dir(spec, 11, x);
    let (_g, out) = out_dir("conv-out");
    convert(&dir.path, &out, &opts(spec, target, slab))?;
    assert!(!part_path(&out, ".part").exists());
    let (_g2, twin) = out_dir("conv-twin");
    write_float_twin(spec, 11, twin_ty, &twin, x, &toy_tokenizer_meta(spec));
    let real = Gguf::open(&twin)?;
    same_gguf(&open_plain(&out), &real)?;
    let (mc, mt) = (Model::load_with(&out, false)?, Model::load_with(&twin, false)?);
    let toks = prompt();
    same(&batch(&mc, &toks), &batch(&mt, &toks), "batch")?;
    same(&each(&mc, &toks), &each(&mt, &toks), "token by token")?;
    Ok(())
}

fn specs() -> Vec<TinySpec> {
    vec![spec_qwen2(), spec_qwen3(), spec_llama(), spec_mistral(), TinySpec { tie: false, ..spec_qwen3() }, TinySpec { qkv_bias: true, ..spec_llama() }]
}

#[test]
fn bf16_kept_equals_the_twin_for_every_architecture_with_tiny_slabs() {
    for s in specs() {
        // 64 bytes per slab: every tensor is written in several slabs
        check(&s, &Extra::default(), Target::Keep, 30, 64).unwrap_or_else(|e| panic!("{s:?}: {e}"));
    }
}

#[test]
fn f16_and_f32_targets_equal_their_twins() {
    for s in [spec_qwen2(), spec_qwen3(), spec_llama()] {
        check(&s, &Extra::default(), Target::F16, 1, 0).unwrap_or_else(|e| panic!("f16 {s:?}: {e}"));
        check(&s, &Extra::default(), Target::F32, 0, 0).unwrap_or_else(|e| panic!("f32 {s:?}: {e}"));
        check(&s, &Extra { dtype: StDtype::F16, ..Extra::default() }, Target::Keep, 1, 100).unwrap_or_else(|e| panic!("f16 kept {s:?}: {e}"));
    }
}

#[test]
fn rope_scaling_survives_the_file() {
    let l3 = TinyRope::Llama3 { factor: 8.0, low: 1.0, high: 4.0, old_ctx: 8192.0 };
    check(&spec_llama(), &Extra { rope: l3, ..Extra::default() }, Target::Keep, 30, 0).unwrap();
    check(&spec_qwen2(), &Extra { rope: TinyRope::Linear(4.0), ..Extra::default() }, Target::Keep, 30, 0).unwrap();
}

#[test]
fn the_file_carries_name_and_file_type() {
    let s = spec_qwen3();
    let dir = float_dir(&s, 5, &Extra::default());
    for (t, ft) in [(Target::Keep, 32u64), (Target::F16, 1), (Target::F32, 0)] {
        let (_g, out) = out_dir("conv-ft");
        convert(&dir.path, &out, &opts(&s, t, 0)).unwrap();
        let g = Gguf::open(&out).unwrap();
        assert_eq!(g.meta["general.file_type"].as_u64(), Some(ft));
        assert_eq!(g.meta["general.name"].as_str(), Some("tiny"));
        assert_eq!(g.tensors.keys().len(), g.tensors.len());
    }
}

#[test]
fn refusals_leave_no_file_behind() {
    let s = spec_qwen3();
    // an MLX (quantized) folder
    let mlx = mlx_dir_with(&s, 3, 32, &Extra::default(), &|_| {}, &|_| {}).unwrap();
    let (_g, out) = out_dir("conv-ref");
    let e = convert(&mlx.path, &out, &opts(&s, Target::Keep, 0)).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_convert_quantized_source"), "{e}");
    // an architecture that is not mapped
    let d = float_dir_with(&s, 3, &Extra::default(), &|c| {
        c["model_type"] = serde_json::json!("gemma3");
        c["architectures"] = serde_json::json!(["Gemma3ForCausalLM"]);
    }, &|_| {});
    let e = convert(&d.path, &out, &opts(&s, Target::Keep, 0)).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_hf_arch"), "{e}");
    // a missing tensor
    let d = float_dir_with(&s, 3, &Extra::default(), &|_| {}, &|r| r.retain(|t| t.name != "model.norm.weight"));
    assert!(convert(&d.path, &out, &opts(&s, Target::Keep, 0)).is_err());
    // an unknown type
    assert_eq!(code_of(&Target::parse("Q9_9").unwrap_err()).as_deref(), Some("err_convert_type"));
    let left: Vec<_> = std::fs::read_dir(out.parent().unwrap()).unwrap().collect();
    assert!(left.is_empty(), "nothing may remain after a refusal: {left:?}");
}

#[test]
fn an_existing_output_is_never_replaced() {
    let s = spec_qwen3();
    let dir = float_dir(&s, 5, &Extra::default());
    let (_g, out) = out_dir("conv-exists");
    std::fs::write(&out, b"precious").unwrap();
    let e = convert(&dir.path, &out, &opts(&s, Target::Keep, 0)).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_convert_output_exists"));
    assert_eq!(std::fs::read(&out).unwrap(), b"precious");
    let e = convert(&dir.path, &out, &opts(&s, Target::Quant(QType::Q8_0), 0)).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_convert_output_exists"));
    assert_eq!(std::fs::read_dir(out.parent().unwrap()).unwrap().count(), 1);
}

#[test]
fn cancelling_deletes_every_partial_file() {
    let s = spec_qwen3();
    let dir = float_dir(&s, 5, &Extra::default());
    for t in [Target::Keep, Target::Quant(QType::Q8_0)] {
        let (_g, out) = out_dir("conv-cancel");
        let o = opts(&s, t, 16);
        let flag = o.cancel.clone();
        // cancel after the third progress report
        let n = std::sync::atomic::AtomicUsize::new(0);
        let o = ConvertOpts {
            progress: Some(Arc::new(move |_| {
                if n.fetch_add(1, Ordering::Relaxed) == 3 {
                    flag.store(true, Ordering::Relaxed);
                }
            })),
            ..o
        };
        let e = convert(&dir.path, &out, &o).unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_convert_cancelled"), "{e}");
        assert_eq!(std::fs::read_dir(out.parent().unwrap()).unwrap().count(), 0, "{t:?}");
    }
}

#[test]
fn quantized_output_equals_the_quantizer_run_on_the_float_file() {
    let s = spec_qwen3();
    let dir = float_dir(&s, 7, &Extra::default());
    for q in [QType::Q8_0, QType::Q4_0] {
        let (_g, out) = out_dir("conv-q");
        let rep = convert(&dir.path, &out, &opts(&s, Target::Quant(q), 0)).unwrap();
        assert_eq!(rep.output_bytes, std::fs::metadata(&out).unwrap().len());
        assert_eq!(std::fs::read_dir(out.parent().unwrap()).unwrap().count(), 1, "the temporary float file must be gone");
        // the same thing done in two steps by hand
        let (_g2, flt) = out_dir("conv-q-float");
        convert(&dir.path, &flt, &opts(&s, Target::Keep, 0)).unwrap();
        let by_hand = flt.with_file_name("by-hand.gguf");
        let src_name = dir.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        quantize::run(&flt, &by_hand, q, &quantize::Options { source_name: src_name, ..Default::default() }).unwrap();
        assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(&by_hand).unwrap(), "{q:?}");
        // and the engine loads and runs it
        let m = Model::load_with(&out, false).unwrap();
        let o = batch(&m, &prompt());
        assert!(o.logits.iter().all(|b| f32::from_bits(*b).is_finite()));
    }
}

// ----------------------------------------------------------------------------------------------------- teeth

#[test]
fn teeth_a_wrong_slab_row_is_caught() {
    let s = spec_qwen3();
    // fault 8: the first row of every slab after the first is written as zeros
    let r = with_fault(8, || check(&s, &Extra::default(), Target::Keep, 30, 64));
    assert!(r.is_err(), "the planted bug must reprove the test");
}

#[test]
fn teeth_a_wrong_metadata_type_is_caught() {
    let s = spec_qwen3();
    // fault 9: token_type written as UINT32 instead of INT32 (llama.cpp would refuse the file)
    let r = with_fault(9, || check(&s, &Extra::default(), Target::Keep, 30, 0));
    assert!(r.is_err());
}

#[test]
fn teeth_a_wrong_offset_is_caught() {
    let s = spec_qwen3();
    // fault 7: the table says every tensor starts 32 bytes later than it does
    let r = with_fault(7, || check(&s, &Extra::default(), Target::Keep, 30, 0));
    assert!(r.is_err());
}

#[test]
fn teeth_the_permutation_fault_of_the_loader_reaches_the_converter() {
    let s = spec_llama();
    let r = with_fault(1, || check(&s, &Extra::default(), Target::Keep, 30, 0));
    assert!(r.is_err(), "the independent twin must disagree with an inverse Q/K permutation");
}

#[test]
fn kv_encoding_round_trips_through_the_reader() {
    // the widest integer type wins inside an array; empty arrays are string arrays; floats are f32
    let big = Value::A(vec![Value::U(1), Value::U(u32::MAX as u64 + 1)]);
    let e = kv_bytes("k", &big).unwrap();
    // key(8+1) + type 9 (4) + elem type 10 (4) + n (8) + 2 * 8
    assert_eq!(e.len(), 9 + 4 + 4 + 8 + 16);
    assert!(kv_bytes("k", &Value::A(vec![Value::U(1), Value::S("x".into())])).is_err());
    assert!(kv_bytes("k", &Value::A(vec![Value::A(vec![])])).is_err());
    assert_eq!(kv_bytes("k", &Value::A(vec![])).unwrap().len(), 9 + 4 + 4 + 8);
}

// ----------------------------------------------------------------------------------------------------- real model

/// REAL model, ignored (needs a float folder on disk, 0.6B is about 1.2 GB):
///   BURITI_TEST_CONVERT_DIR=<folder with config.json, tokenizer.json, model.safetensors>   [BURITI_TEST_CONVERT_OUT=<scratch dir>]
///   [BURITI_TEST_CONVERT_GGUF=<the same model as a llama.cpp-converted GGUF: the known-good token ids>]
/// `cargo test convert_real -- --ignored --nocapture --test-threads=1`. Reads the folder and writes two files (about 1.2 GB
/// BF16 and 1.2 GB F16) into the scratch directory, which is emptied afterwards.
#[test]
#[ignore]
fn convert_real_folder_matches_the_loader_bit_for_bit() {
    let Some(dir) = std::env::var_os("BURITI_TEST_CONVERT_DIR").map(PathBuf::from) else { return };
    convert_real_check(&dir, std::env::var_os("BURITI_TEST_CONVERT_GGUF").map(PathBuf::from), std::env::var_os("BURITI_TEST_CONVERT_OUT").map(PathBuf::from).unwrap_or_else(std::env::temp_dir));
}

/// The body of the real-folder check (also called by `real_tests::st_real_all`): the converted files (keep and F16) against the loader,
/// bit for bit, and the token ids against `known` (a GGUF of the same model) when given. Writes into a scratch folder under `out`.
pub(crate) fn convert_real_check(dir: &std::path::Path, known: Option<PathBuf>, out_root: PathBuf) {
    let scratch = out_root.join(format!("buriti-convert-real-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _c = Cleanup(scratch.clone());
    let texts = ["The capital of France is", "def fibonacci(n):\n    if n < 2:\n        return n\n    return", "Olá, tudo bem? 你好 \u{1F600} 12345"];
    for (target, float_as) in [(Target::Keep, None), (Target::F16, Some(Dtype::F16))] {
        let out = scratch.join(format!("{}.gguf", target.name()));
        let t0 = std::time::Instant::now();
        let rep = convert(&dir, &out, &ConvertOpts { target, ..Default::default() }).unwrap();
        eprintln!("{}: {} bytes in {:?}, tensors {}", target.name(), rep.output_bytes, t0.elapsed(), rep.tensors);
        // the folder loaded directly by the loader (virtual GGUF) with the same float policy
        let virt = crate::hfmodel::arch::build_virtual_gguf(&dir, &crate::hfmodel::arch::BuildOpts { float_as, ..Default::default() }).unwrap();
        let mv = Model::from_gguf(virt, false).unwrap();
        let mf = Model::load_with(&out, false).unwrap();
        // token ids: plain texts and the chat template
        let mut prompts: Vec<Vec<u32>> = texts.iter().map(|t| mv.tok.encode_plain(t)).collect();
        let chat = [crate::engine::ChatMsg { role: "user".into(), content: "Hello! What is 12345 + 678?".into() }];
        prompts.push(mv.tok.chat_prompt(&chat));
        for (i, t) in texts.iter().enumerate() {
            assert_eq!(mf.tok.encode_plain(t), prompts[i], "plain ids of text {i}");
        }
        assert_eq!(mf.tok.chat_prompt(&chat), *prompts.last().unwrap(), "chat template ids");
        if let Some(g) = known.clone() {
            let known = Model::load_with(&g, false).unwrap();
            for (i, t) in texts.iter().enumerate() {
                assert_eq!(known.tok.encode_plain(t), prompts[i], "ids vs the reference GGUF, text {i}");
            }
            assert_eq!(known.tok.chat_prompt(&chat), *prompts.last().unwrap(), "chat ids vs the reference GGUF");
            eprintln!("token ids equal the reference GGUF on {} prompts", prompts.len());
        }
        for (i, ids) in prompts.iter().enumerate() {
            same(&batch(&mv, ids), &batch(&mf, ids), &format!("{} prompt {i} batch", target.name())).unwrap();
            same(&each(&mv, ids), &each(&mf, ids), &format!("{} prompt {i} token by token", target.name())).unwrap();
        }
        eprintln!("{}: logits and KV bytes bit-identical to the loader on {} prompts", target.name(), prompts.len());
        std::fs::remove_file(&out).unwrap();
    }
}

/// The whole path with a real `tokenizer.json` (not the test override): ids of the file equal the ids of the virtual GGUF.
#[test]
fn tokenizer_json_survives_the_file() {
    use crate::hfmodel::testkit::write_text;
    let s = TinySpec { vocab: 320, ..spec_qwen3() };
    let dir = float_dir(&s, 5, &Extra::default());
    write_text(&dir.path, "tokenizer.json", &crate::hfmodel::testkit_tok::toy_tokenizer_json(44, &[("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)]));
    let (_g, out) = out_dir("conv-tok");
    convert(&dir.path, &out, &ConvertOpts::default()).unwrap();
    let virt = Model::from_gguf(crate::hfmodel::open_dir(&dir.path).unwrap(), false).unwrap();
    let file = Model::load_with(&out, false).unwrap();
    for t in ["hello world", "abab cdcd\nline two", "<|im_start|>user\nhi<|im_end|>", "ünï cödé 你好"] {
        assert_eq!(file.tok.encode_plain(t), virt.tok.encode_plain(t), "{t:?}");
    }
    let chat = [crate::engine::ChatMsg { role: "user".into(), content: "hi".into() }];
    assert_eq!(file.tok.chat_prompt(&chat), virt.tok.chat_prompt(&chat));
    let toks = virt.tok.encode_plain("hello world");
    same(&batch(&virt, &toks), &batch(&file, &toks), "logits").unwrap();
}

/// Ignored helper: writes the converted file of `BURITI_TEST_CONVERT_DIR` to `BURITI_TEST_CONVERT_FILE` (type
/// `BURITI_TEST_CONVERT_TYPE`, default F16), so another program (the llama.cpp server) can be pointed at it.
#[test]
#[ignore]
fn convert_real_write_file() {
    let (Some(dir), Some(out)) = (std::env::var_os("BURITI_TEST_CONVERT_DIR"), std::env::var_os("BURITI_TEST_CONVERT_FILE")) else { return };
    let target = Target::parse(&std::env::var("BURITI_TEST_CONVERT_TYPE").unwrap_or_else(|_| "F16".into())).unwrap();
    let rep = convert(std::path::Path::new(&dir), std::path::Path::new(&out), &ConvertOpts { target, ..Default::default() }).unwrap();
    eprintln!("wrote {} bytes in {} ms", rep.output_bytes, rep.elapsed_ms);
}
