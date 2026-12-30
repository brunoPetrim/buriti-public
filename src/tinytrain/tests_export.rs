//! The export (DS-8d): the file holds every tensor and every key, the own engine loads it and gives the logits of the trainer's
//! forward (F32, and F16 with a looser bound), and the tokenizer the engine reads from the FILE gives the ids of `tinydata`.
//! Planted defects 1 to 5 of `BURITI_PLANT_A72_TX` fail here.
//!
//! What these tests cannot say: whether llama.cpp loads the file. The keys it needs are asserted one by one (the list comes from
//! reading its loader, see `export.rs`), but no llama.cpp ever opened such a file.

use std::path::{Path, PathBuf};

use super::export::{dtype_of, export, gguf_bytes, llama_cpp_loadable, metadata, q8_ready, ExportOpts, FloatKind, Kv, ALIGN};
use super::model::{Init, Layout, TinyConfig, TinyModel};
use super::run::Plan;
use super::Rng;
use crate::native::gguf::{Dtype, Gguf, Value};
use crate::tinydata::Vocab;

/// A folder of one test, removed when the value is dropped (nothing is left in the temporary folder of the system).
pub(super) struct Tmp(pub PathBuf);

impl Tmp {
    pub(super) fn new(tag: &str) -> Tmp {
        let d = std::env::temp_dir().join(format!("buriti-a72-tx-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).expect("a temporary folder");
        Tmp(d)
    }
    pub(super) fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A shape the engine's loader accepts (the one of `tests_model.rs`, `engine_cfg`, with two layers).
pub(super) fn micro_cfg(n_vocab: usize, q_rank: usize, tied: bool, moe_norm: bool) -> TinyConfig {
    TinyConfig {
        n_vocab,
        n_ctx: 16,
        n_layer: 2,
        n_dense: 1,
        n_embd: 32,
        n_head: 2,
        qk_nope: 8,
        qk_rope: 8,
        v_head: 8,
        kv_rank: 8,
        q_rank,
        n_ff: 48,
        n_expert: 4,
        n_expert_used: 2,
        n_shared: 1,
        n_ff_exp: 16,
        moe_norm,
        moe_scale: if moe_norm { 2.5 } else { 1.0 },
        tied,
        eps: 1e-6,
        rope_base: 10000.0,
    }
}

/// Weights far from the careful start of a run (the recipe of `tests_model.rs`, `rand_model`): every path carries a signal.
pub(super) fn noisy_model(cfg: TinyConfig, seed: u64) -> TinyModel<f32> {
    let lay = Layout::new(&cfg);
    let mut rng = Rng::new(seed);
    let mut p = vec![0f32; lay.n_params];
    for s in &lay.slots {
        for x in p[s.span.r()].iter_mut() {
            let u = rng.f();
            *x = match s.init {
                Init::One => 1.0 + 0.2 * u,
                Init::Embed => u,
                Init::Uniform(_) => 2.0 / (s.span.cols as f32).sqrt() * u,
            };
        }
    }
    TinyModel::from_params(cfg, p).expect("a valid shape")
}

/// The logits after every token, from the own engine reading the FILE (one token at a time, its real cache in f16).
pub(super) fn engine_logits(path: &Path, tk: &[u32], n_ctx: usize) -> Vec<Vec<f32>> {
    // the planted defects of the engine's own deepseek2 tests are global: take their lock while the engine computes
    crate::native::model::ds2_tests::locked(|| {
        let g = Gguf::open(path).expect("the exported file opens");
        let em = crate::native::model::Model::from_gguf(g, false).expect("the engine loads the exported file as a deepseek2 model");
        let mut s = em.new_session(n_ctx);
        let mut out = Vec::with_capacity(tk.len());
        for (i, &t) in tk.iter().enumerate() {
            em.forward(&mut s, t, i, true);
            out.push(s.logits.clone());
        }
        out
    })
}

/// A sequence of `n` tokens below 256 whose every router decision is clear in the trainer's forward (the engine keeps its cache in
/// f16: a decision that close to a tie could fall the other way without any defect).
pub(super) fn clear_sequence(m: &TinyModel<f32>, n: usize, seed: u32) -> Vec<u32> {
    (0..300u32)
        .map(|k| (0..n as u32).map(|i| (i * 37 + (seed + k) * 11) % 256).collect::<Vec<u32>>())
        .find(|tk| m.forward(tk).router_gaps().iter().all(|&g| g >= 0.01))
        .expect("none of 300 test sequences has clear router decisions everywhere")
}

/// The largest difference between the trainer's logits and the engine's, as a share of the largest logit of the position.
pub(super) fn worst_share(m: &TinyModel<f32>, path: &Path, tk: &[u32]) -> f64 {
    let mine = m.forward(tk).logits;
    let engine = engine_logits(path, tk, m.cfg.n_ctx);
    let v = m.cfg.n_vocab;
    let mut worst_share = 0f64;
    for (i, row) in engine.iter().enumerate() {
        assert_eq!(row.len(), v, "the vocabulary of the engine");
        let big = row.iter().fold(0f32, |a, b| a.max(b.abs())) as f64;
        assert!(big > 1e-3, "the engine's logits at position {i} are all near zero");
        let mut worst = 0f64;
        for (a, b) in mine[i * v..(i + 1) * v].iter().zip(row) {
            worst = worst.max((*a as f64 - *b as f64).abs());
        }
        worst_share = worst_share.max(worst / big);
    }
    worst_share
}

fn meta_u(g: &Gguf, key: &str) -> u64 {
    g.meta.get(key).and_then(Value::as_u64).unwrap_or_else(|| panic!("the file has no number under {key}"))
}

fn meta_f(g: &Gguf, key: &str) -> f64 {
    g.meta.get(key).and_then(Value::as_f64).unwrap_or_else(|| panic!("the file has no float under {key}"))
}

/// Every tensor of the layout is in the file under its name, with its shape, on a 32-byte boundary and with the very bytes of
/// the weights; and every key that the two loaders read is there with the value of the model. The query rank of this shape (12)
/// gives a norm vector of 48 bytes, so the padding between two tensors is exercised. Catches plants 1, 2 and 4.
#[test]
fn a72_tx_file_holds_every_tensor_and_key() {
    let tmp = Tmp::new("file");
    let vocab = Vocab::from_merges(vec![(104, 101), (108, 108), (256, 257)]).unwrap();
    let c = micro_cfg(vocab.len(), 12, true, false);
    let m = noisy_model(c.clone(), 7);
    let path = tmp.path("m.gguf");
    let rep = export(&m, &vocab, &path, &ExportOpts::default()).expect("the export");
    assert_eq!(rep.bytes, std::fs::metadata(&path).unwrap().len());
    assert_eq!((rep.tensors, rep.params), (m.lay.slots.len(), m.p.len()));
    assert!(!super::export::part_path(&path).exists(), "the .part file must be gone after the export");

    let g = Gguf::open(&path).expect("the file opens");
    assert_eq!(g.tensors.len(), m.lay.slots.len(), "the number of tensors");
    for s in &m.lay.slots {
        let info = g.tensors.get(&s.name).unwrap_or_else(|| panic!("tensor {} is not in the file", s.name));
        assert_eq!(info.dims, s.dims, "the shape of {}", s.name);
        assert_eq!(Gguf::dtype_of(info), Some(Dtype::F32), "the type of {}", s.name);
        assert_eq!(info.offset % ALIGN, 0, "{} does not start on a multiple of {ALIGN}", s.name);
        let want: Vec<u8> = m.p[s.span.r()].iter().flat_map(|x| x.to_le_bytes()).collect();
        let got = g.mmap.get(info.offset..info.offset + want.len()).unwrap_or_else(|| panic!("tensor {} runs past the end of the file", s.name));
        assert!(got == &want[..], "the bytes of {} in the file are not the weights", s.name);
    }

    assert_eq!(g.meta.get("general.architecture").and_then(Value::as_str), Some("deepseek2"));
    assert_eq!(g.meta.get("general.name").and_then(Value::as_str), Some("tiny-deepseek"));
    let k = |x: &str| format!("deepseek2.{x}");
    // (key, value): what llama.cpp b13683 and the own engine read (the list and the lines are at the top of export.rs)
    let want: Vec<(&str, usize)> = vec![
        ("context_length", c.n_ctx),
        ("embedding_length", c.n_embd),
        ("block_count", c.n_layer),
        ("vocab_size", c.n_vocab),
        ("feed_forward_length", c.n_ff),
        ("attention.head_count", c.n_head),
        ("attention.head_count_kv", 1),
        ("attention.key_length", c.kv_rank + c.qk_rope),
        ("attention.value_length", c.kv_rank),
        ("attention.key_length_mla", c.qk_nope + c.qk_rope),
        ("attention.value_length_mla", c.v_head),
        ("attention.kv_lora_rank", c.kv_rank),
        ("attention.q_lora_rank", c.q_rank),
        ("leading_dense_block_count", c.n_dense),
        ("rope.dimension_count", c.qk_rope),
        ("expert_count", c.n_expert),
        ("expert_used_count", c.n_expert_used),
        ("expert_shared_count", c.n_shared),
        ("expert_feed_forward_length", c.n_ff_exp),
        ("expert_gating_func", 1),
    ];
    for (key, v) in want {
        assert_eq!(meta_u(&g, &k(key)), v as u64, "{key}");
    }
    assert!((meta_f(&g, &k("attention.layer_norm_rms_epsilon")) - 1e-6).abs() < 1e-9);
    assert!((meta_f(&g, &k("rope.freq_base")) - 10000.0).abs() < 1e-3);
    assert!((meta_f(&g, &k("expert_weights_scale")) - 1.0).abs() < 1e-6);
    assert_eq!(meta_u(&g, "general.file_type"), 0);

    assert_eq!(g.meta.get("tokenizer.ggml.model").and_then(Value::as_str), Some("gpt2"));
    assert_eq!(g.meta.get("tokenizer.ggml.pre").and_then(Value::as_str), Some("deepseek-llm"));
    assert_eq!(meta_u(&g, "tokenizer.ggml.bos_token_id"), vocab.bos() as u64);
    assert_eq!(meta_u(&g, "tokenizer.ggml.eos_token_id"), vocab.eos() as u64);
    assert_eq!(g.meta.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool), Some(true));
    assert!(!g.meta.contains_key("tokenizer.chat_template"), "the tiny model has no chat template");
}

/// The exact type of every value on disk (llama.cpp reads a count only as UINT32 and the merges only as an array of strings, an
/// empty one included), and the plain query: the key is written as 0, never left out.
#[test]
fn a72_tx_metadata_has_the_types_llama_cpp_reads() {
    let vocab = Vocab::from_merges(Vec::new()).unwrap();
    let c = micro_cfg(vocab.len(), 0, false, true);
    let meta = metadata(&c, &vocab, &ExportOpts { float: FloatKind::F16, name: "x".into() }).unwrap();
    let get = |key: &str| meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()).unwrap_or_else(|| panic!("no key {key}"));
    assert_eq!(meta[0].0, "general.architecture");
    assert_eq!(get("deepseek2.attention.q_lora_rank"), Kv::U32(0));
    assert_eq!(get("deepseek2.block_count"), Kv::U32(2));
    assert_eq!(get("deepseek2.expert_weights_norm"), Kv::Bool(true));
    assert_eq!(get("deepseek2.expert_weights_scale"), Kv::F32(2.5));
    assert_eq!(get("general.file_type"), Kv::U32(1));
    assert_eq!(get("tokenizer.ggml.merges"), Kv::StrArr(Vec::new()), "no merges is still an array of strings");
    match get("tokenizer.ggml.token_type") {
        Kv::I32Arr(t) => {
            assert_eq!(t.len(), 258);
            assert_eq!((t[0], t[256], t[257]), (1, 3, 3), "bytes are normal tokens, the two marks are control tokens");
        }
        other => panic!("token_type must be an array of INT32, it is {other:?}"),
    }
    match get("tokenizer.ggml.tokens") {
        Kv::StrArr(t) => assert_eq!(t.len(), 258),
        other => panic!("tokens must be an array of strings, it is {other:?}"),
    }
    let mut keys: Vec<&str> = meta.iter().map(|(k, _)| k.as_str()).collect();
    let n = keys.len();
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), n, "a key is written twice");
    // the header of the bytes: magic, version 3, the two counts
    let m = noisy_model(c, 3);
    let b = gguf_bytes(&m, &vocab, &ExportOpts::default()).unwrap();
    assert_eq!(&b[..4], b"GGUF");
    assert_eq!(u32::from_le_bytes([b[4], b[5], b[6], b[7]]), 3);
    assert_eq!(u64::from_le_bytes(b[8..16].try_into().unwrap()), m.lay.slots.len() as u64);
    assert_eq!(b.len() % ALIGN, 0);
}

/// The own engine loads the exported F32 file and gives the logits of the trainer's forward, two shapes, 12 positions each.
/// Bound: 2% of the largest logit of the position, the bound of `tests_model.rs` for the same comparison in memory (the engine
/// keeps the latent and the rotary key in f16 and has its own vectorised softmax and SiLU). Catches plants 1 and 2 as well.
#[test]
fn a72_tx_engine_logits_equal_the_trainer_f32() {
    let tmp = Tmp::new("f32");
    let vocab = Vocab::from_merges(Vec::new()).unwrap();
    for (label, c, seed) in [("low-rank query, tied", micro_cfg(258, 16, true, false), 61u64), ("plain query, own output matrix, renormalised routing", micro_cfg(258, 0, false, true), 62)] {
        let m = noisy_model(c, seed);
        let path = tmp.path(&format!("m{seed}.gguf"));
        export(&m, &vocab, &path, &ExportOpts::default()).expect("the export");
        let tk = clear_sequence(&m, 12, seed as u32);
        let share = worst_share(&m, &path, &tk);
        eprintln!("  {label}: largest difference to the engine, as a share of the largest logit: {share:.2e}");
        assert!(share <= 0.02, "{label}: the engine reading the exported file differs from the trainer by {share:e} of the largest logit");
    }
}

/// The F16 file: the matrices are F16, the norm vectors and the router stay F32, the file is smaller, and the engine's logits are
/// within 4% of the largest logit of the trainer's (the F32 bound, doubled: a weight in F16 is off by at most 2^-11 of its value,
/// far below the 2%, but the sum over a path is not bounded here by more than this estimate). Catches plant 5.
#[test]
fn a72_tx_f16_file_is_smaller_and_close() {
    let tmp = Tmp::new("f16");
    let vocab = Vocab::from_merges(Vec::new()).unwrap();
    let m = noisy_model(micro_cfg(258, 16, true, false), 63);
    let (p32, p16) = (tmp.path("a.gguf"), tmp.path("b.gguf"));
    let r32 = export(&m, &vocab, &p32, &ExportOpts::default()).unwrap();
    let r16 = export(&m, &vocab, &p16, &ExportOpts { float: FloatKind::F16, name: "tiny-deepseek".into() }).unwrap();
    assert!(r16.bytes < r32.bytes * 3 / 4, "the F16 file ({} bytes) is not clearly smaller than the F32 one ({})", r16.bytes, r32.bytes);
    {
        let g = Gguf::open(&p16).unwrap();
        for s in &m.lay.slots {
            let want = dtype_of(&s.name, &s.dims, FloatKind::F16);
            assert_eq!(Gguf::dtype_of(&g.tensors[&s.name]), Some(want), "{}", s.name);
            let one_d_or_router = s.dims.len() < 2 || s.name.ends_with("ffn_gate_inp.weight");
            assert_eq!(want == Dtype::F32, one_d_or_router, "{}", s.name);
        }
        assert_eq!(meta_u(&g, "general.file_type"), 1);
    }
    let tk = clear_sequence(&m, 12, 5);
    let share = worst_share(&m, &p16, &tk);
    eprintln!("  F16 file: largest difference to the engine, as a share of the largest logit: {share:.2e}");
    assert!(share <= 0.04, "the engine reading the F16 file differs from the trainer by {share:e} of the largest logit");
}

/// The tokenizer the engine builds from the exported FILE gives the ids of `tinydata` on hard text (digits, punctuation runs, other
/// scripts, line ends, trailing spaces), for a trained vocabulary and for one whose two merges compete. Catches plants 3 and 4.
#[test]
fn a72_tx_exported_tokenizer_gives_the_ids_of_tinydata() {
    let tmp = Tmp::new("tok");
    let corpus = "The cat and the dog played with the ball. The cat sat. The dog ran and ran.\nA cat, a dog and a bird: all of them played!\n123 456 the 7th cat ate 12 fish at 3.14 o'clock...\n";
    let mut tr = crate::tinydata::Trainer::new();
    for _ in 0..3 {
        tr.feed(corpus.as_bytes());
    }
    let trained = tr.finish(330, 2).expect("a vocabulary");
    assert!(trained.merges().len() >= 10, "the test vocabulary learnt only {} merges", trained.merges().len());
    let competing = Vocab::from_merges(vec![(97, 98), (98, 99)]).unwrap();
    let texts = [
        "The cat and the dog played with the ball.",
        " the cat",
        "abc ab bc abcabc",
        "numbers 12 345 6789 and 3.14",
        "line one\nline two\r\n\r\nline four",
        "  two spaces  and trailing   ",
        "\"Why?\" said the cat... (no answer!!)",
        "h\u{e9}llo w\u{f6}rld, \u{f1}and\u{fa}",
        "\u{4f60}\u{597d} world \u{65e5}\u{672c}\u{8a9e} \u{d55c}\u{ad6d}\u{c5b4}",
        "emoji \u{1f600}\u{1f600} end",
        "",
        " ",
        "\n",
    ];
    for (i, vocab) in [trained, competing].iter().enumerate() {
        let m = noisy_model(micro_cfg(vocab.len(), 16, true, false), 70 + i as u64);
        let path = tmp.path(&format!("t{i}.gguf"));
        export(&m, vocab, &path, &ExportOpts::default()).expect("the export");
        let g = Gguf::open(&path).expect("the file opens");
        let tok = match crate::native::Tokenizer::from_gguf(&g) {
            Ok(t) => t,
            Err(e) => panic!("the engine refuses the tokenizer of the exported file: {e}"),
        };
        assert_eq!(tok.vocab_size(), vocab.len());
        assert_eq!(tok.bos(), Some(vocab.bos()), "the beginning-of-text id of the file");
        for id in 0..vocab.bos() {
            assert_eq!(tok.token_bytes(id), vocab.token_bytes(id), "the bytes of token {id}");
        }
        for t in texts {
            assert_eq!(tok.encode_plain(t), vocab.encode(t.as_bytes()), "vocabulary {i}, text {t:?}");
        }
    }
}

/// What cannot be written is refused in plain English, and the two presets fit both loaders and the Q8_0 rule.
#[test]
fn a72_tx_refuses_what_cannot_be_written() {
    let vocab = Vocab::from_merges(Vec::new()).unwrap();
    let c = micro_cfg(258, 16, true, false);
    // another vocabulary size
    let other = Vocab::from_merges(vec![(97, 98)]).unwrap();
    assert!(gguf_bytes(&noisy_model(c.clone(), 1), &other, &ExportOpts::default()).unwrap_err().contains("vocabulary"));
    // a weight that is not a number
    let mut m = noisy_model(c.clone(), 1);
    m.p[5] = f32::NAN;
    assert!(gguf_bytes(&m, &vocab, &ExportOpts::default()).unwrap_err().contains("not a number"));
    // a weight too large for F16 (fine as F32)
    let mut m = noisy_model(c.clone(), 1);
    let at = m.lay.slot("token_embd.weight").unwrap().span.off;
    m.p[at] = 1.0e6;
    assert!(gguf_bytes(&m, &vocab, &ExportOpts::default()).is_ok());
    assert!(gguf_bytes(&m, &vocab, &ExportOpts { float: FloatKind::F16, name: "x".into() }).unwrap_err().contains("F16"));
    // a shape the engine does not load
    let mut bad = c.clone();
    bad.kv_rank = 12;
    assert!(gguf_bytes(&noisy_model(bad, 1), &vocab, &ExportOpts::default()).is_err());
    // the "lite" layer counts of llama.cpp with a low-rank query
    let mut lite = c.clone();
    lite.n_layer = 27;
    assert!(llama_cpp_loadable(&lite).is_err());
    lite.q_rank = 0;
    assert!(llama_cpp_loadable(&lite).is_ok());

    assert!(!q8_ready(&c), "a latent of 8 values cannot be packed in blocks of 32");
    for p in [Plan::tiny(), Plan::small()] {
        let pc = p.model_cfg(p.vocab_size);
        pc.engine_loadable().unwrap_or_else(|e| panic!("{}: {e}", p.name));
        llama_cpp_loadable(&pc).unwrap_or_else(|e| panic!("{}: {e}", p.name));
        assert!(q8_ready(&pc), "{}: a matrix of this size has rows that are not a multiple of 32 values", p.name);
    }
}
